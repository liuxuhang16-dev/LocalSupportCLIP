from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .config import DATASETS
from .data import canonical_dataset


@dataclass(frozen=True)
class DatasetLayout:
    directory: str
    image_directory: str
    split_file: str


COOP_LAYOUTS = {
    "SUN397": DatasetLayout("sun397", "SUN397", "split_zhou_SUN397.json"),
    "DTD": DatasetLayout("dtd", "images", "split_zhou_DescribableTextures.json"),
    "Caltech101": DatasetLayout("caltech-101", "101_ObjectCategories", "split_zhou_Caltech101.json"),
    "UCF101": DatasetLayout("ucf101", "UCF-101-midframes", "split_zhou_UCF101.json"),
    "Flowers102": DatasetLayout("oxford_flowers", "jpg", "split_zhou_OxfordFlowers.json"),
    "StanfordCars": DatasetLayout("stanford_cars", "", "split_zhou_StanfordCars.json"),
    "EuroSAT": DatasetLayout("eurosat", "2750", "split_zhou_EuroSAT.json"),
    "OxfordPets": DatasetLayout("oxford_pets", "images", "split_zhou_OxfordPets.json"),
    "Food101": DatasetLayout("food-101", "images", "split_zhou_Food101.json"),
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _validate_rows(rows: list[dict], data_root: Path, check_files: bool = True) -> list[dict]:
    if not rows:
        raise ValueError("manifest is empty")
    mapping: dict[int, str] = {}
    seen: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    normalized = []
    for index, row in enumerate(rows, 1):
        split = str(row["split"])
        if split not in seen:
            raise ValueError(f"invalid split at row {index}: {split}")
        label, name = int(row["label"]), str(row["class_name"])
        if label in mapping and mapping[label] != name:
            raise ValueError(f"class mapping conflict for label {label}")
        mapping[label] = name
        path = Path(row["path"])
        if path.is_absolute():
            raise ValueError("manifest paths must be relative to data-root")
        resolved = data_root / path
        if check_files and not resolved.is_file():
            raise FileNotFoundError(resolved)
        key = resolved.resolve().as_posix()
        if any(key in paths for other, paths in seen.items() if other != split):
            raise ValueError(f"support/query split overlap: {path}")
        seen[split].add(key)
        normalized.append({"split": split, "path": path.as_posix(), "label": label, "class_name": name})
    labels = sorted(mapping)
    if labels != list(range(len(labels))):
        raise ValueError("labels must be contiguous [0,C)")
    for split in ("train", "test"):
        if not seen[split]:
            raise ValueError(f"manifest has no {split} rows")
    return normalized


def build_coop_manifest(dataset: str, data_root: Path, split_file: Path | None = None,
                        check_files: bool = True) -> list[dict]:
    dataset = canonical_dataset(dataset)
    if dataset not in COOP_LAYOUTS:
        raise ValueError(f"{dataset} does not use a CoOp JSON split")
    layout = COOP_LAYOUTS[dataset]
    dataset_root = data_root / layout.directory
    split_path = split_file or dataset_root / layout.split_file
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    if not {"train", "val", "test"} <= set(payload):
        raise ValueError("CoOp split requires train, val, and test")
    rows = []
    for source, target in (("train", "train"), ("val", "validation"), ("test", "test")):
        for item in payload[source]:
            if not isinstance(item, list) or len(item) != 3:
                raise ValueError(f"invalid CoOp item in {source}")
            relative, label, class_name = item
            image = dataset_root / layout.image_directory / relative
            rows.append({"split": target, "path": _relative(image, data_root),
                         "label": int(label), "class_name": str(class_name)})
    return _validate_rows(rows, data_root, check_files)


def build_fgvc_manifest(data_root: Path, check_files: bool = True) -> list[dict]:
    root = data_root / "fgvc_aircraft"
    variants = [line.strip() for line in (root / "variants.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = {name: index for index, name in enumerate(variants)}
    rows = []
    for source, target in (("train", "train"), ("val", "validation"), ("test", "test")):
        for line in (root / f"images_variant_{source}.txt").read_text(encoding="utf-8").splitlines():
            image_id, class_name = line.strip().split(" ", 1)
            rows.append({"split": target, "path": _relative(root / "images" / f"{image_id}.jpg", data_root),
                         "label": labels[class_name], "class_name": class_name})
    return _validate_rows(rows, data_root, check_files)


def validate_imagenet_name(name: str, key: str) -> str:
    """Reject missing display names and bare WordNet IDs before CLIP tokenization."""
    name = name.strip() if isinstance(name, str) else ""
    if not name.replace("_", " ").strip() or re.fullmatch(r"n[0-9]{8}", name, re.I):
        raise ValueError(f"Invalid ImageNet name for {key}. Rebuild the manifest with semantic class names.")
    return name


def _read_class_names(path: Path) -> dict[str, str]:
    def collect(pairs):
        names = {}
        for folder, name in pairs:
            if not folder or not folder.strip() or folder.strip() in names:
                raise ValueError(f"Missing or duplicate ImageNet folder {folder!r} in {path}")
            names[folder.strip()] = name
        return names

    with path.open(newline="", encoding="utf-8-sig") as handle:
        if path.suffix.lower() == ".json":
            names = json.load(handle, object_pairs_hook=collect)
            if not isinstance(names, dict):
                raise ValueError("ImageNet JSON must map folder names to class names")
            return names
        if path.suffix.lower() == ".txt":
            pairs = []
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                fields = line.split(maxsplit=1)
                if len(fields) != 2:
                    raise ValueError(f"Expected folder and class name at {path} line {number}")
                pairs.append(fields)
            return collect(pairs)
        rows = csv.DictReader(handle)
        if not {"folder", "class_name"} <= set(rows.fieldnames or []):
            raise ValueError("class-name CSV requires folder,class_name")
        return collect((row["folder"], row["class_name"]) for row in rows)


def _imagenet_names(base: Path, class_names: Path | None) -> dict[str, str]:
    if class_names is not None:
        return _read_class_names(class_names)
    # CoOp keeps classnames.txt beside images/. TorchVision uses the image root.
    roots = [base.parent, base] if base.name == "images" else [base]
    for root in roots:
        if (root / "classnames.txt").is_file():
            return _read_class_names(root / "classnames.txt")
    if (base / "meta.bin").is_file():
        from torchvision.datasets.imagenet import load_meta_file
        wnid_to_classes, _ = load_meta_file(base)
        return {folder: classes[0] for folder, classes in wnid_to_classes.items() if classes}
    raise FileNotFoundError(
        "ImageNet requires CoOp classnames.txt, TorchVision meta.bin, or an explicit "
        "--class-names mapping (TXT, JSON or CSV)."
    )


def build_imagenet_manifest(data_root: Path, class_names: Path | None = None,
                            check_files: bool = True) -> list[dict]:
    candidates = [data_root / "imagenet" / "images", data_root / "ImageNet" / "images",
                  data_root / "imagenet", data_root / "ImageNet", data_root]
    base = next((p for p in candidates if (p / "train").is_dir() and (p / "val").is_dir()), None)
    if base is None:
        raise FileNotFoundError("expected ImageNet train/ and val/ class directories under data-root")
    train_root, val_root = base / "train", base / "val"
    folders = sorted(p.name for p in train_root.iterdir() if p.is_dir())
    if not folders:
        raise ValueError("ImageNet train directory has no class folders")
    if any(not (val_root / folder).is_dir() for folder in folders):
        raise ValueError("ImageNet val must be arranged into the same class folders as train")
    names = _imagenet_names(base, class_names)
    missing = set(folders) - set(names)
    if missing:
        raise ValueError(f"Missing ImageNet class names for {sorted(missing)[:3]}. Check --class-names.")
    unknown = set(names) - set(folders)
    if unknown:
        raise ValueError(f"class-name mapping contains unknown folders: {sorted(unknown)[:3]}")
    names = {folder: validate_imagenet_name(names[folder], folder) for folder in folders}
    rows = []
    for label, folder in enumerate(folders):
        display = names[folder]
        for split, directory in (("train", train_root / folder), ("test", val_root / folder)):
            images = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
            if not images:
                raise ValueError(f"ImageNet class {folder} has no {split} images")
            rows.extend({"split": split, "path": _relative(image, data_root), "label": label,
                         "class_name": display} for image in images)
    return _validate_rows(rows, data_root, check_files)


def build_dataset_manifest(dataset: str, data_root: str | Path, split_file: str | Path | None = None,
                           class_names: str | Path | None = None, check_files: bool = True) -> list[dict]:
    dataset, root = canonical_dataset(dataset), Path(data_root)
    if dataset == "ImageNet":
        return build_imagenet_manifest(root, None if class_names is None else Path(class_names), check_files)
    if dataset == "FGVCAircraft":
        return build_fgvc_manifest(root, check_files)
    return build_coop_manifest(dataset, root, None if split_file is None else Path(split_file), check_files)


def write_manifest(rows: list[dict], output: str | Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "path", "label", "class_name"])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)


assert set(COOP_LAYOUTS) | {"ImageNet", "FGVCAircraft"} == set(DATASETS)


def sample_support_rows(rows: list[dict], shots: int, seed: int) -> list[dict]:
    """Select K original train identities per class with a local deterministic RNG."""
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            grouped[int(row["label"])].append(row)
    labels = sorted(grouped)
    if labels != list(range(len(labels))):
        raise ValueError("training labels must be contiguous [0,C)")
    rng, selected = random.Random(seed), []
    for label in labels:
        if len(grouped[label]) < shots:
            raise ValueError(f"class {label} has fewer than K images")
        selected.extend(rng.sample(grouped[label], shots))
    return selected

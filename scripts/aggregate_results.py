#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))
from local_support_clip.config import BACKBONES, DATASETS, SHOTS, SUPPORT_SEEDS


def split(value: str, cast=str):
    return [cast(x.strip()) for x in value.split(",") if x.strip()]


def aggregate(input_root: Path, backbones, datasets, shots, seeds):
    raw, missing = [], []
    for backbone in backbones:
        tag = "rn50" if backbone == "RN50" else "vit_b16"
        for dataset in datasets:
            for shot in shots:
                for seed in seeds:
                    path = input_root / tag / dataset / f"{shot}shot" / f"seed{seed}" / "evaluation.json"
                    if not path.is_file():
                        missing.append(str(path))
                        continue
                    row = json.loads(path.read_text())
                    raw.append({"backbone": backbone, "dataset": dataset, "shot": shot,
                                "seed": seed, "accuracy": float(row["accuracy"])})
    if missing:
        raise RuntimeError("incomplete result grid; missing:\n" + "\n".join(missing))
    seed_means = []
    for backbone in backbones:
        for dataset in datasets:
            for shot in shots:
                values = [r["accuracy"] for r in raw if r["backbone"] == backbone and r["dataset"] == dataset and r["shot"] == shot]
                seed_means.append({"backbone": backbone, "dataset": dataset, "shot": shot,
                                   "seed_mean_accuracy": statistics.fmean(values)})
    macro = []
    for backbone in backbones:
        for shot in shots:
            values = [r["seed_mean_accuracy"] for r in seed_means if r["backbone"] == backbone and r["shot"] == shot]
            macro.append({"backbone": backbone, "shot": shot,
                          "dataset_macro_accuracy": statistics.fmean(values), "dataset_count": len(values)})
    return raw, seed_means, macro


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main() -> int:
    p = argparse.ArgumentParser(description="Strict seed means and complete dataset macro aggregation.")
    p.add_argument("--input-root", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--backbones", default=",".join(BACKBONES))
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--shots", default=",".join(map(str, SHOTS)))
    p.add_argument("--seeds", default=",".join(map(str, SUPPORT_SEEDS)))
    args = p.parse_args()
    raw, seed_means, macro = aggregate(Path(args.input_root), split(args.backbones), split(args.datasets), split(args.shots, int), split(args.seeds, int))
    output = Path(args.output_dir)
    write_csv(output / "all_results.csv", raw)
    write_csv(output / "seed_means.csv", seed_means)
    write_csv(output / "dataset_macro.csv", macro)
    for row in macro:
        print(f"{row['backbone']} {row['shot']}-shot: {row['dataset_macro_accuracy']:.6f} ({row['dataset_count']} datasets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

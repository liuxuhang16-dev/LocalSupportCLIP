# Learning from Local Support Evidence for Few-Shot CLIP Projector Adaptation

This repository implements SC-Classifier and SG-Prox for few-shot adaptation of OpenAI CLIP. SC-Classifier combines visual support prototypes with frozen text prototypes to form fixed class anchors. SG-Prox uses variation across augmented views of each support image to regularize updates to the visual projector.

## Method

Each original support image is one **support identity**. Its stochastic augmentations are **augmented views**, not additional identities. Before adaptation, normalized projected features are averaged within each support identity to obtain cross-view consensus, then averaged by class to form visual support prototypes. These prototypes are fused with frozen text prototypes using `beta_K = K/(K+1)` and normalized to obtain **fixed classification anchors**.

SG-Prox standardizes **within-identity variation** in the pre-projector feature space. At epoch `t`, classification and the geometry term use the same augmented view. For `N=K*C`, the objective is:

```text
L = L_CE + c_prox/N * ((1-alpha_geo)*R_iso + alpha_geo*R_geo)
R_iso = ||W-W0||_F^2
R_geo = mean_i ||(W-W0)e_i,t||_2^2
```

SC-Classifier uses `(tau*z*T + gamma*tau*z*A)/(1+gamma)`. Only the visual projection matrix `W` is optimized. The visual encoder, text encoder, projection bias, text representations, text prototypes, and fixed classification anchors remain frozen. Adaptation uses support tensors only; evaluation is a separate process.

## Environment installation

The dependency versions are pinned to the environment used for the included tests. OpenAI CLIP is installed from a fixed public upstream revision.

```bash
conda env create -f environment.yml
conda activate scsg
pip install -r requirements.txt
```

CUDA-specific PyTorch wheels may require the installation command documented by PyTorch for the local CUDA runtime. The synthetic tests run on CPU.

## Dataset preparation

Supported registry names are:

```text
ImageNet, SUN397, DTD, Caltech101, UCF101, Flowers102,
StanfordCars, FGVCAircraft, EuroSAT, OxfordPets, Food101
```

Place the datasets and split files under `/path/to/datasets` using the [documented directory layout](docs/formats.md). The manifest builder converts nine CoOp-style JSON splits, the official FGVC-Aircraft text files, and the ImageNet `train/` and `val/` class folders to a common CSV format.

```bash
python tools/build_manifest.py \
  --dataset DATASET \
  --data-root /path/to/datasets \
  --output /path/to/datasets/manifests/DATASET.csv
```

The generated manifest contains `split,path,label,class_name`. Paths are relative to `--data-root`, labels are contiguous, and train/test paths must be disjoint. An optional `--split-file` overrides a CoOp JSON split.

For ImageNet, place CoOp's `classnames.txt` next to the `images/` directory, use TorchVision's `meta.bin`, or supply `--class-names` (TXT, JSON or CSV). Each folder needs a semantic name such as `goldfish`. If an older manifest contains WordNet IDs in the class-name column, rebuild it and regenerate the ImageNet feature caches before training. See [ImageNet directory and mapping formats](docs/formats.md#imagenet).

Create frozen text prototypes, 300-view support features, and deterministic evaluation features:

```bash
python tools/prepare_features.py \
  --config configs/rn50.yaml \
  --dataset DATASET \
  --manifest /path/to/datasets/manifests/DATASET.csv \
  --data-root /path/to/datasets \
  --shots 1 --seed 1 \
  --output-root /path/to/datasets \
  --device cuda:0 --number-workers 4
```

Run feature preparation for every required backbone, shot, and support seed. It samples exactly `K` support identities per class, preserves identity order across views, writes 300 augmented views, and never augments evaluation images.

## Configuration

The packaged configurations use:

```text
backbones={RN50,ViT-B/16}
shots={1,2,4,8,16}; support seeds={1,2,3}
num_views=300; adaptation_epochs=300
Adam(lr=1e-4, eps=1e-4); CosineAnnealingLR; tau=100
gamma=0.1; alpha_geo=0.5; c_prox=1; proximal scaling=1/(K*C)
view_index=zero_based_epoch_index % num_views
```

RN50 uses the native attention-pooling `c_proj` matrix and its frozen bias. ViT-B/16 uses the native `visual.proj` matrix, transposed internally to the common `[output,input]` convention, and has no projection bias.

## Training

The generic command selects any registered dataset with `--dataset`:

```bash
python scripts/train.py \
  --config configs/rn50.yaml \
  --dataset DATASET --data-root /path/to/datasets \
  --shots 1 --seed 1 \
  --output-dir /path/to/output/rn50/DATASET/1shot/seed1 \
  --device cuda:0 --num-workers 4
```

Training saves only the final-epoch checkpoint. It does not perform early stopping or query-based checkpoint selection.

## Independent checkpoint evaluation

Evaluation loads a saved final checkpoint in a new process and never adapts the projector:

```bash
python scripts/evaluate.py \
  --config configs/rn50.yaml \
  --checkpoint /path/to/checkpoint_final.pt \
  --dataset DATASET --data-root /path/to/datasets \
  --shots 1 --seed 1 \
  --output-dir /path/to/output/rn50/DATASET/1shot/seed1 \
  --device cuda:0 --num-workers 4
```

The evaluator verifies backbone, dataset, shot, seed, epoch, view count, and ordered class-name mapping before inference.

## RN50 and ViT-B/16 examples

RN50:

```bash
python scripts/train.py --config configs/rn50.yaml \
  --dataset SUN397 --data-root /path/to/datasets --shots 1 --seed 1 \
  --output-dir /path/to/output/rn50/SUN397/1shot/seed1 --device cuda:0
```

ViT-B/16:

```bash
python scripts/train.py --config configs/vit_b16.yaml \
  --dataset DTD --data-root /path/to/datasets --shots 4 --seed 2 \
  --output-dir /path/to/output/vit_b16/DTD/4shot/seed2 --device cuda:0
```

## Complete experiment grid

The default command trains and independently evaluates `2 backbones x 11 datasets x 5 shots x 3 seeds`:

```bash
python scripts/run_grid.py \
  --data-root /path/to/datasets \
  --output-root /path/to/output \
  --device cuda:0 --num-workers 4
```

Use `--configs`, `--datasets`, `--shots`, `--seeds`, and `--stage` to select a subset or a single stage. `--dry-run` prints commands without executing them. Any failed command is reported and makes the grid process return a nonzero status.

## Checkpoint format

`checkpoint_final.pt` contains the adapted visual projection matrix, frozen projection bias or `None`, fixed anchors, frozen text prototypes, backbone, dataset, shot, support seed, final epoch, view count, ordered class names, SC-Classifier and SG-Prox settings, optimizer settings, the resolved configuration, and training metrics. The checkpoint contains no dataset path. Cache and checkpoint schemas are documented in `docs/formats.md`.

## Dependencies and licenses

OpenAI CLIP, PyTorch, TorchVision, NumPy, PyYAML, and Pillow are external dependencies and are not copied into this repository. Dataset images and CoOp-compatible split files are not included. The package license applies only to code in this repository. See `THIRD_PARTY_NOTICES.md` for dependency sources and licenses, and verify each dataset's terms before use.

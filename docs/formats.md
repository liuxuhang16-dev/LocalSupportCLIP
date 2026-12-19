# Cache and Checkpoint Formats

## Dataset directories and manifests

`tools/build_manifest.py` supports all registry entries through one interface. It reads the following standard layouts relative to `--data-root`:

| Registry name | Dataset directory | Image directory | Split definition |
|---|---|---|---|
| SUN397 | `sun397` | `SUN397` | `split_zhou_SUN397.json` |
| DTD | `dtd` | `images` | `split_zhou_DescribableTextures.json` |
| Caltech101 | `caltech-101` | `101_ObjectCategories` | `split_zhou_Caltech101.json` |
| UCF101 | `ucf101` | `UCF-101-midframes` | `split_zhou_UCF101.json` |
| Flowers102 | `oxford_flowers` | `jpg` | `split_zhou_OxfordFlowers.json` |
| StanfordCars | `stanford_cars` | dataset directory | `split_zhou_StanfordCars.json` |
| FGVCAircraft | `fgvc_aircraft` | `images` | official `variants.txt` and `images_variant_{train,val,test}.txt` |
| EuroSAT | `eurosat` | `2750` | `split_zhou_EuroSAT.json` |
| OxfordPets | `oxford_pets` | `images` | `split_zhou_OxfordPets.json` |
| Food101 | `food-101` | `images` | `split_zhou_Food101.json` |

The generated CSV columns are `split,path,label,class_name`. Split values are `train`, `validation`, or `test`; paths are relative to the user-supplied root; labels are contiguous integers. The builder verifies image existence, a consistent label/name map, and disjoint train and test paths. `--split-file` can select an alternate compatible CoOp JSON explicitly.

### ImageNet

Use matching `train/<class-folder>/` and `val/<class-folder>/` directories under `imagenet/images`, `ImageNet/images`, `imagenet`, `ImageNet`, or the supplied root. The builder checks name sources in order.

1. An explicit `--class-names` file in CoOp TXT format, a JSON object mapping folders to names, or a CSV with `folder,class_name` columns.
2. CoOp's `classnames.txt` beside the `images/` directory, then inside the directory containing `train/` and `val/`.
3. TorchVision's `meta.bin` in the directory containing `train/` and `val/`.

For CoOp TXT files, put one folder ID and its full display name on each line.

```text
n01440764 tench
n01443537 goldfish
n01484850 great white shark
```

The selected mapping must cover each class folder exactly once. Missing names and bare WordNet IDs are rejected before prompt generation.

## Constants cache

`constants.pt` contains `w0` in `[output,input]` orientation, a frozen `bias` or `None`, normalized `text_prototypes` `[output,classes]`, ordered `class_names`, and provenance metadata. The metadata records the native CLIP projector source and confirms that no CLIP parameter is trainable during extraction.

## Support cache

`support.pt` contains `features` `[300,K*C,input]`, labels `[K*C]`, and metadata. The identity axis contains original support images and remains fixed across all augmented views.

## Evaluation cache

`test.pt` contains deterministic pre-projector features `[images,input]`, labels, and metadata declaring `split=test`. It is opened only by the independent evaluation process.

## Final checkpoint

The final checkpoint stores the adapted visual projection matrix, frozen bias, fixed anchors, frozen text prototypes, ordered classes, cell identifiers, resolved protocol, optimizer settings, and training diagnostics. It excludes raw images, feature caches, optimizer momentum, and personal paths.

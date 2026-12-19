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

The remaining registry entry uses standard `train/<class-folder>/...` and `val/<class-folder>/...` directories under either `imagenet/images`, `ImageNet/images`, `imagenet`, `ImageNet`, or the supplied root. Its validation directory must already be arranged into the same class folders as training. When TorchVision `meta.bin` is present, semantic class names are read from it. Otherwise folder names are used by default; `--class-names` accepts a JSON `folder -> display name` mapping or a CSV with `folder,class_name` columns.

The generated CSV columns are `split,path,label,class_name`. Split values are `train`, `validation`, or `test`; paths are relative to the user-supplied root; labels are contiguous integers. The builder verifies image existence, a consistent label/name map, and disjoint train and test paths. `--split-file` can select an alternate compatible CoOp JSON explicitly.

## Constants cache

`constants.pt` contains `w0` in `[output,input]` orientation, a frozen `bias` or `None`, normalized `text_prototypes` `[output,classes]`, ordered `class_names`, and provenance metadata. The metadata records the native CLIP projector source and confirms that no CLIP parameter is trainable during extraction.

## Support cache

`support.pt` contains `features` `[300,K*C,input]`, labels `[K*C]`, and metadata. The identity axis contains original support images and remains fixed across all augmented views.

## Evaluation cache

`test.pt` contains deterministic pre-projector features `[images,input]`, labels, and metadata declaring `split=test`. It is opened only by the independent evaluation process.

## Final checkpoint

The final checkpoint stores the adapted visual projection matrix, frozen bias, fixed anchors, frozen text prototypes, ordered classes, cell identifiers, resolved protocol, optimizer settings, and training diagnostics. It excludes raw images, feature caches, optimizer momentum, and personal paths.

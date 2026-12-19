# Third-Party Notices

No third-party source code, dataset, split file, pretrained weight, feature
cache, or adapted checkpoint is distributed in this package.

| Component | Official project | Use | License handling |
|---|---|---|---|
| OpenAI CLIP | `https://github.com/openai/CLIP` | Frozen image/text encoders and pretrained projector | External pinned dependency; upstream MIT license applies |
| PyTorch and TorchVision | `https://pytorch.org/` | Tensor operations, optimization, transforms, loading | External dependencies; upstream licenses apply |
| NumPy | `https://numpy.org/` | Numerical utilities | External dependency; upstream BSD license applies |
| PyYAML | `https://pyyaml.org/` | Configuration loading | External dependency; upstream MIT license applies |
| Pillow | `https://python-pillow.org/` | Image decoding | External dependency; upstream HPND license applies |
| CoOp dataset splits | `https://github.com/KaiyangZhou/CoOp` | Optional compatible split protocol | Not included; obtain from the official project subject to its terms |

The augmentation is implemented with public TorchVision transforms. No
Tip-Adapter source code is included. Dataset licenses and access conditions are
dataset-specific and remain the user's responsibility.

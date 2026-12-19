# Frozen Protocol Checklist

- Method: SC-Classifier + SG-Prox
- Backbones: OpenAI CLIP RN50 and ViT-B/16
- Datasets: ImageNet, SUN397, DTD, Caltech101, UCF101, Flowers102,
  StanfordCars, FGVCAircraft, EuroSAT, OxfordPets, Food101
- Shots: 1, 2, 4, 8, 16
- Support seeds: 1, 2, 3
- Augmented views per support identity: 300
- Adaptation epochs: 300
- View schedule: zero-based epoch index modulo 300
- Trainable state: visual projection matrix only
- Frozen state: visual encoder, text encoder, projection bias, text
  representations, text prototypes, fixed anchors, all remaining CLIP state
- Optimizer: Adam, learning rate 0.0001, epsilon 0.0001
- Scheduler: CosineAnnealingLR with T_max=300
- Logit scale: 100
- SC mixture: gamma=0.1; beta_K=K/(K+1)
- SG mixture: alpha_geo=0.5; c_prox=1
- Proximal scale: exactly one external factor 1/(K*C)
- Evaluation: final epoch only on test; no early stopping or checkpoint selection
- Inductive boundary: adaptation accepts support tensors only

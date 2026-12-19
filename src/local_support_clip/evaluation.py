from __future__ import annotations

import torch
import torch.nn.functional as F

from .method import sc_logits


@torch.no_grad()
def evaluate_projector(
    query_features: torch.Tensor,
    query_labels: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    text_prototypes: torch.Tensor,
    anchors: torch.Tensor,
    tau: float,
    gamma: float,
    batch_size: int = 1024,
) -> dict[str, object]:
    predictions = []
    for start in range(0, len(query_features), batch_size):
        h = query_features[start:start + batch_size].to(w.device)
        z = F.normalize(F.linear(h, w, bias), dim=-1)
        predictions.append(sc_logits(z, text_prototypes, anchors, tau, gamma).argmax(dim=1).cpu())
    predicted = torch.cat(predictions)
    correct = int(predicted.eq(query_labels.cpu()).sum())
    return {
        "accuracy": 100.0 * correct / len(query_labels),
        "correct": correct,
        "count": len(query_labels),
        "predictions": predicted,
    }

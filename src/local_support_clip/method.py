from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .config import ExperimentConfig
from .projector import trainable_parameter_names


@dataclass(frozen=True)
class SupportGeometry:
    identity_mean: torch.Tensor
    identity_rms: torch.Tensor


def cyclic_view_indices(epochs: int, num_views: int) -> list[int]:
    if epochs <= 0 or num_views <= 0:
        raise ValueError("epochs and num_views must be positive")
    return [epoch_index % num_views for epoch_index in range(epochs)]


@torch.no_grad()
def build_fixed_anchors(
    support_features: torch.Tensor,
    support_labels: torch.Tensor,
    w0: torch.Tensor,
    bias: torch.Tensor | None,
    text_prototypes: torch.Tensor,
    shots: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-view consensus, visual prototypes, and fixed SC anchors.

    Shapes are support_features [V,N,Din], W0 [Dout,Din], text [Dout,C].
    The N axis contains support identities; augmented views never become new
    identities.
    """
    if support_features.ndim != 3 or support_labels.ndim != 1:
        raise ValueError("support features/labels must have shapes [V,N,D] and [N]")
    views, identities, input_dim = support_features.shape
    output_dim, projector_input_dim = w0.shape
    if identities != support_labels.numel() or input_dim != projector_input_dim:
        raise ValueError("support/projector dimensions do not match")
    if text_prototypes.shape[0] != output_dim or shots <= 0:
        raise ValueError("text prototype dimensions or shots are invalid")
    class_count = text_prototypes.shape[1]
    expected = torch.arange(class_count, device=support_labels.device)
    if not torch.equal(torch.unique(support_labels, sorted=True), expected):
        raise ValueError("support labels must cover contiguous classes [0,C)")
    if any(int((support_labels == c).sum()) != shots for c in range(class_count)):
        raise ValueError("every class must contain exactly K support identities")

    center_sum = torch.zeros(identities, output_dim, device=w0.device, dtype=torch.float32)
    for view in support_features:
        view_on_device = view.to(device=w0.device, dtype=torch.float32)
        center_sum.add_(F.normalize(F.linear(view_on_device, w0, bias), dim=-1))
    identity_centers = F.normalize(center_sum / views, dim=-1)
    visual = torch.stack(
        [F.normalize(identity_centers[support_labels == c].sum(dim=0), dim=0)
         for c in range(class_count)],
        dim=1,
    )
    beta = shots / (shots + 1.0)
    anchors = F.normalize((1.0 - beta) * text_prototypes + beta * visual, dim=0)
    return visual.detach(), anchors.detach()


@torch.no_grad()
def build_support_geometry(features: torch.Tensor, epsilon: float = 1e-12) -> SupportGeometry:
    if features.ndim != 3:
        raise ValueError("features must be [V,N,D]")
    views, identities, dimension = features.shape
    identity_mean = torch.zeros(identities, dimension, dtype=torch.float64, device=features.device)
    for view in features:
        identity_mean.add_(view.double())
    identity_mean.div_(views)
    sum_squares = torch.zeros(identities, dtype=torch.float64, device=features.device)
    for view in features:
        sum_squares.add_((view.double() - identity_mean).square().sum(dim=1))
    identity_rms = torch.sqrt(sum_squares / (views * dimension) + epsilon)
    if not torch.isfinite(identity_mean).all() or not torch.isfinite(identity_rms).all():
        raise ValueError("support geometry contains NaN or Inf")
    if bool((identity_rms <= epsilon**0.5).any()):
        raise ValueError("a support identity has zero within-identity variation")
    return SupportGeometry(identity_mean.float().detach(), identity_rms.float().detach())


def standardized_residual(view: torch.Tensor, geometry: SupportGeometry) -> torch.Tensor:
    return (view - geometry.identity_mean) / geometry.identity_rms[:, None]


def sc_logits(
    projected_features: torch.Tensor,
    text_prototypes: torch.Tensor,
    anchors: torch.Tensor,
    tau: float,
    gamma: float,
) -> torch.Tensor:
    text_scores = tau * projected_features.matmul(text_prototypes)
    anchor_scores = tau * projected_features.matmul(anchors)
    return (text_scores + gamma * anchor_scores) / (1.0 + gamma)


def sg_prox_penalty(
    w: torch.Tensor,
    w0: torch.Tensor,
    residual: torch.Tensor,
    alpha_geo: float,
    c_prox: float,
    support_size: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Support-conditioned proximal penalty with one external 1/N factor."""
    if support_size <= 0 or residual.shape[0] != support_size:
        raise ValueError("support_size must equal the number of support identities")
    delta = w - w0
    r_iso = delta.square().sum()
    r_geo = F.linear(residual, delta).square().sum(dim=1).mean()
    internal = (1.0 - alpha_geo) * r_iso + alpha_geo * r_geo
    penalty = (c_prox / support_size) * internal
    return penalty, {"r_iso": r_iso, "r_geo": r_geo, "r_internal": internal}


def adapt_projector(
    support_features: torch.Tensor,
    support_labels: torch.Tensor,
    w0: torch.Tensor,
    bias: torch.Tensor | None,
    text_prototypes: torch.Tensor,
    shots: int,
    config: ExperimentConfig,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, dict[str, Any]]:
    """Inductively adapt W using support tensors only.

    Deliberately no query/test argument exists in this API.
    """
    config.validate()
    if support_features.shape[0] != config.num_views:
        raise ValueError("support cache view count differs from the resolved protocol")
    if not torch.isfinite(support_features).all():
        raise ValueError("support features contain NaN or Inf")
    device = w0.device
    features = support_features.detach().to(dtype=torch.float32)
    labels = support_labels.to(device=device, dtype=torch.long)
    frozen_w0 = w0.detach().clone()
    frozen_bias = None if bias is None else bias.detach().clone()
    frozen_text = F.normalize(text_prototypes.detach().clone(), dim=0)
    _, anchors = build_fixed_anchors(features, labels, frozen_w0, frozen_bias, frozen_text, shots)
    geometry_cpu = build_support_geometry(features, config.geometry_epsilon)
    geometry = SupportGeometry(
        geometry_cpu.identity_mean.to(device), geometry_cpu.identity_rms.to(device)
    )
    anchor_before = anchors.detach().cpu().clone()
    mean_before = geometry.identity_mean.detach().cpu().clone()
    rms_before = geometry.identity_rms.detach().cpu().clone()

    w = torch.nn.Parameter(frozen_w0.clone(), requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=config.learning_rate, eps=config.adam_epsilon)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.adaptation_epochs)
    schedule = cyclic_view_indices(config.adaptation_epochs, config.num_views)
    final_loss = float("nan")
    max_gradient_norm = 0.0
    for view_index in schedule:
        view = features[view_index].to(device=device, dtype=torch.float32)
        z = F.normalize(F.linear(view, w, frozen_bias), dim=-1)
        logits = sc_logits(z, frozen_text, anchors, config.tau, config.gamma)
        classification = F.cross_entropy(logits, labels)
        residual = standardized_residual(view, geometry)
        regularizer, _ = sg_prox_penalty(
            w, frozen_w0, residual, config.alpha_geo, config.c_prox, labels.numel()
        )
        loss = classification + regularizer
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite adaptation loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if w.grad is None or not torch.isfinite(w.grad).all():
            raise FloatingPointError("missing or non-finite projector gradient")
        max_gradient_norm = max(max_gradient_norm, float(w.grad.norm().detach()))
        optimizer.step()
        scheduler.step()
        final_loss = float(loss.detach())

    if not torch.equal(anchor_before, anchors.detach().cpu()):
        raise RuntimeError("fixed anchors changed during adaptation")
    if not torch.equal(mean_before, geometry.identity_mean.detach().cpu()):
        raise RuntimeError("support identity means changed during adaptation")
    if not torch.equal(rms_before, geometry.identity_rms.detach().cpu()):
        raise RuntimeError("support RMS statistics changed during adaptation")
    metrics = {
        "final_loss": final_loss,
        "max_gradient_norm": max_gradient_norm,
        "view_schedule": schedule,
        "support_size": int(labels.numel()),
        "effective_proximal_coefficient": config.c_prox / labels.numel(),
        "trainable_parameter_count": w.numel(),
        "trainable_parameter_names": trainable_parameter_names(),
        "anchors_fixed": True,
        "query_accessed": False,
    }
    return w.detach(), frozen_bias, anchors.detach(), metrics

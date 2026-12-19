"""Implementation of SC-Classifier with SG-Prox."""

from .config import ExperimentConfig, load_config
from .method import (
    SupportGeometry,
    adapt_projector,
    build_fixed_anchors,
    build_support_geometry,
    cyclic_view_indices,
    sc_logits,
    sg_prox_penalty,
)

__all__ = [
    "ExperimentConfig",
    "SupportGeometry",
    "adapt_projector",
    "build_fixed_anchors",
    "build_support_geometry",
    "cyclic_view_indices",
    "load_config",
    "sc_logits",
    "sg_prox_penalty",
]

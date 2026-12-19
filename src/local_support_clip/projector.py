from __future__ import annotations

import torch

PROJECTOR_SHAPES = {"RN50": (1024, 2048), "ViT-B/16": (512, 768)}


def freeze_clip_model(model: torch.nn.Module) -> None:
    """Freeze every CLIP parameter before cached feature extraction."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)


def extract_native_projector(model: torch.nn.Module, backbone: str) -> tuple[torch.Tensor, torch.Tensor | None, str]:
    """Return the native visual projector as package-wide [output,input]."""
    freeze_clip_model(model)
    if backbone == "RN50":
        layer = model.visual.attnpool.c_proj
        result = layer.weight.detach().float().clone(), layer.bias.detach().float().clone(), "visual.attnpool.c_proj.weight"
    elif backbone == "ViT-B/16":
        native = model.visual.proj
        if native is None or native.ndim != 2:
            raise ValueError("ViT-B/16 visual.proj must be a matrix")
        result = native.detach().float().T.contiguous().clone(), None, "visual.proj"
    else:
        raise ValueError(f"unsupported backbone {backbone!r}")
    if tuple(result[0].shape) != PROJECTOR_SHAPES[backbone]:
        raise ValueError(f"unexpected {backbone} visual projector shape: {tuple(result[0].shape)}")
    return result


def trainable_parameter_names() -> list[str]:
    """Names exposed by the adaptation optimizer."""
    return ["visual_projection_matrix"]


def rn50_attention_pool_preprojection(attnpool: torch.nn.Module, spatial_features: torch.Tensor) -> torch.Tensor:
    """Run CLIP AttentionPool2d through attention, stopping before c_proj."""
    import torch.nn.functional as F
    x=spatial_features.reshape(spatial_features.shape[0],spatial_features.shape[1],-1).permute(2,0,1)
    x=torch.cat([x.mean(dim=0,keepdim=True),x],dim=0)
    x=x+attnpool.positional_embedding[:,None,:].to(dtype=x.dtype,device=x.device)
    dimension=x.shape[-1]
    identity=torch.eye(dimension,dtype=attnpool.c_proj.weight.dtype,device=x.device)
    zero=torch.zeros(dimension,dtype=attnpool.c_proj.weight.dtype,device=x.device)
    output,_=F.multi_head_attention_forward(
        query=x,key=x,value=x,embed_dim_to_check=dimension,num_heads=attnpool.num_heads,
        q_proj_weight=attnpool.q_proj.weight,k_proj_weight=attnpool.k_proj.weight,
        v_proj_weight=attnpool.v_proj.weight,in_proj_weight=None,
        in_proj_bias=torch.cat([attnpool.q_proj.bias,attnpool.k_proj.bias,attnpool.v_proj.bias]),
        bias_k=None,bias_v=None,add_zero_attn=False,dropout_p=0.0,
        out_proj_weight=identity,out_proj_bias=zero,use_separate_proj_weight=True,
        training=attnpool.training,need_weights=False,
    )
    return output[0]

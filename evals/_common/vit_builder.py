"""Shared construction/loading of timm ViTs for third-party SSL checkpoints.

DINO (v1), iBOT and MoCo-v3 all released plain DeiT/timm-style ViT backbones:
their state dicts use timm's key names (``cls_token``, ``pos_embed``,
``patch_embed.proj.*``, ``blocks.{i}.{norm1,attn,norm2,mlp}.*``, ``norm.*``), so
they can be loaded into a stock ``timm.models.VisionTransformer`` rather than
vendoring three near-identical ViT implementations. This module holds the parts
those loaders share: architecture construction, key normalisation, position
embedding resampling, and the strictness checks that would otherwise be easy to
silently get wrong.
"""

import logging

import torch
from timm.layers import resample_abs_pos_embed
from timm.models.vision_transformer import VisionTransformer

logger = logging.getLogger(__name__)

# ViT architectures shared by DINO, iBOT and MoCo-v3. Note that MoCo-v3's ViT-S
# is *not* the DeiT-S/DINO ViT-S: it uses 12 heads rather than 6 (see
# https://github.com/facebookresearch/moco-v3/blob/main/vits.py), so num_heads
# is always spelled out by the caller rather than inferred from embed_dim.
VIT_ARCH_CONFIGS = {
    "vit_small": {"embed_dim": 384, "depth": 12, "num_heads": 6},
    "vit_base": {"embed_dim": 768, "depth": 12, "num_heads": 12},
    "vit_large": {"embed_dim": 1024, "depth": 24, "num_heads": 16},
}


def build_timm_vit(embed_dim, depth, num_heads, patch_size, img_size=224, drop_path=0.0, num_classes=0):
    """
    Build a stock timm ViT matching the DeiT-style architecture used by DINO/iBOT/MoCo-v3.

    Parameters
    ----------
    embed_dim : int
        Transformer width.
    depth : int
        Number of transformer blocks.
    num_heads : int
        Number of attention heads.
    patch_size : int
        Patch size in pixels.
    img_size : int, default=224
        Input image size the model is built for.
    drop_path : float, default=0.0
        Stochastic depth rate.
    num_classes : int, default=0
        Number of classes for the head. 0 gives a headless feature extractor.

    Returns
    -------
    timm.models.VisionTransformer
        Randomly initialised model with the requested geometry.
    """
    return VisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        num_classes=num_classes,
        drop_path_rate=drop_path,
    )


def clean_state_dict(state_dict, strip_prefixes=(), drop_prefixes=()):
    """
    Normalise a checkpoint's keys into timm ViT key names.

    Parameters
    ----------
    state_dict : dict
        Raw ``{key: tensor}`` mapping from the checkpoint.
    strip_prefixes : sequence of str
        Prefixes to remove from keys (e.g. ``"module.base_encoder."``). The
        first matching prefix is stripped.
    drop_prefixes : sequence of str
        Prefixes identifying keys to discard entirely, i.e. the SSL-specific
        projection/prediction heads that are not part of the backbone.

    Returns
    -------
    dict
        State dict with backbone keys only, in timm naming.
    """
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix in strip_prefixes:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
                break
        if any(new_key.startswith(prefix) for prefix in drop_prefixes):
            continue
        cleaned[new_key] = value
    return cleaned


def load_vit_state_dict(model, state_dict, model_name="model", allow_missing=()):
    """
    Load a backbone state dict into a timm ViT, resampling position embeddings.

    The released checkpoints all store 224px position embeddings; when the eval
    runs at another resolution they are bicubically resampled the same way the
    upstream repos do at inference time.

    Parameters
    ----------
    model : timm.models.VisionTransformer
        Model to load the weights into.
    state_dict : dict
        Backbone state dict, already normalised by :func:`clean_state_dict`.
    model_name : str, default="model"
        Name used in error messages.
    allow_missing : sequence of str
        Keys that may legitimately be absent from the checkpoint.

    Raises
    ------
    RuntimeError
        If any backbone weight is missing from the checkpoint, or the
        checkpoint carries weights the model has no place for. Both indicate
        an architecture mismatch that would otherwise silently evaluate a
        partially random encoder.
    """
    state_dict = dict(state_dict)

    if "pos_embed" in state_dict:
        ckpt_pos_embed = state_dict["pos_embed"]
        model_pos_embed = model.pos_embed
        if ckpt_pos_embed.shape != model_pos_embed.shape:
            num_prefix_tokens = model.num_prefix_tokens
            new_grid = model.patch_embed.grid_size
            logger.info(
                f"Resampling '{model_name}' position embedding from {tuple(ckpt_pos_embed.shape)}"
                f" to {tuple(model_pos_embed.shape)} (grid {new_grid})"
            )
            state_dict["pos_embed"] = resample_abs_pos_embed(
                ckpt_pos_embed,
                new_size=list(new_grid),
                num_prefix_tokens=num_prefix_tokens,
                interpolation="bicubic",
                antialias=True,
            )

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in missing if k not in set(allow_missing)]
    if missing:
        raise RuntimeError(f"Missing weights when loading '{model_name}': {missing}")
    if unexpected:
        raise RuntimeError(
            f"Unexpected weights when loading '{model_name}': {unexpected}."
            " The checkpoint does not match the architecture it was loaded into."
        )
    logger.info(f"Loaded backbone weights for '{model_name}' ({len(state_dict)} tensors)")


def extract_state_dict(checkpoint, candidate_keys=("state_dict", "model", "teacher", "student")):
    """
    Pull the tensor mapping out of a checkpoint that may or may not be wrapped.

    Parameters
    ----------
    checkpoint : dict
        Object returned by ``torch.load``.
    candidate_keys : sequence of str
        Keys to look for, in order, when the checkpoint is a wrapper dict.

    Returns
    -------
    dict
        The ``{key: tensor}`` state dict.
    """
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint type: {type(checkpoint)}")
    if all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        return checkpoint
    for key in candidate_keys:
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]
    raise ValueError(f"Could not find a state dict in checkpoint with keys {list(checkpoint.keys())}")

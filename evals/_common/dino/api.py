"""
API for loading DINO (v1) pretrained models.

DINO is self-distillation with no labels: a student matches a momentum teacher's
output distribution over multi-crop views. All released checkpoints are
ImageNet-1k pretrained, and are the *teacher* backbone weights (the DINO
projection head is not included in the ``*_pretrain.pth`` files).

The released ViT backbones are plain DeiT-style ViTs whose state dicts already
use timm's key names, so they load into a stock ``timm`` VisionTransformer.

References
----------
- Paper: "Emerging Properties in Self-Supervised Vision Transformers",
  Caron et al., ICCV 2021. https://arxiv.org/abs/2104.14294
- Code: https://github.com/facebookresearch/dino
"""

import logging
import os
from inspect import getsourcefile

import torch

from ..downloads import download_weights
from ..resnet_encoder import (
    build_resnet,
    load_resnet_state_dict,
    resnet_config,
    strip_fc,
    wrap_resnet,
)
from ..timm_vit import TimmViTWrapper
from ..vit_builder import build_timm_vit, extract_state_dict, load_vit_state_dict

logger = logging.getLogger(__name__)

DINO_SOURCE_DIR = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
DEFAULT_CACHE = os.path.join(DINO_SOURCE_DIR, ".cache")

_BASE_URL = "https://dl.fbaipublicfiles.com/dino"

# Official DINO checkpoints, all ImageNet-1k pretrained.
# https://github.com/facebookresearch/dino#pretrained-models
model_name_to_url = {
    "dino_vits16": f"{_BASE_URL}/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth",
    "dino_vits8": f"{_BASE_URL}/dino_deitsmall8_pretrain/dino_deitsmall8_pretrain.pth",
    "dino_vitb16": f"{_BASE_URL}/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth",
    "dino_vitb8": f"{_BASE_URL}/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth",
    "dino_resnet50": f"{_BASE_URL}/dino_resnet50_pretrain/dino_resnet50_pretrain.pth",
}

# Local cache filenames, kept identical to the upstream filenames so a manually
# downloaded checkpoint drops straight into the cache directory.
model_name_to_weights = {name: os.path.basename(url) for name, url in model_name_to_url.items()}

# Architecture of each checkpoint. DINO's "DeiT-S" is the standard ViT-S with
# 6 heads (unlike MoCo-v3's 12-head ViT-S).
MODEL_CONFIGS = {
    "dino_vits16": {"embed_dim": 384, "depth": 12, "num_heads": 6, "patch_size": 16},
    "dino_vits8": {"embed_dim": 384, "depth": 12, "num_heads": 6, "patch_size": 8},
    "dino_vitb16": {"embed_dim": 768, "depth": 12, "num_heads": 12, "patch_size": 16},
    "dino_vitb8": {"embed_dim": 768, "depth": 12, "num_heads": 12, "patch_size": 8},
    "dino_resnet50": {"patch_size": 32},
}

# Shorthand aliases accepted for --pretrained-checkpoint.
NAME_ALIASES = {
    "vits16": "dino_vits16",
    "vits8": "dino_vits8",
    "vitb16": "dino_vitb16",
    "vitb8": "dino_vitb8",
    "resnet50": "dino_resnet50",
    "r50": "dino_resnet50",
    "small": "dino_vits16",
    "base": "dino_vitb16",
    # Upstream filename stems, so a checkpoint name copied from the DINO README works.
    "dino_deitsmall16": "dino_vits16",
    "dino_deitsmall8": "dino_vits8",
    "dino_vitbase16": "dino_vitb16",
    "dino_vitbase8": "dino_vitb8",
}


def _canonicalize(model_name):
    """Map a user-supplied model name onto a key of ``model_name_to_url``."""
    name = model_name.lower().removesuffix("_pretrain")
    for candidate in (name, NAME_ALIASES.get(name), f"dino_{name}"):
        if candidate in model_name_to_url:
            return candidate
    raise ValueError(f"Unrecognized DINO model '{model_name}'. Available models are: {list(model_name_to_url.keys())}.")


def load_pretrained_model(
    model_name,
    pretrained_dir=None,
    download=True,
    drop_path=0.0,
    global_pool=False,
    img_size=224,
    device=None,
):
    """
    Load a pretrained DINO (v1) model.

    Parameters
    ----------
    model_name : str
        One of the keys in ``model_name_to_url``, or a shorthand such as
        ``'vits16'``, ``'vitb8'`` or ``'resnet50'``.
    pretrained_dir : str, optional
        Directory to cache weights in. Defaults to ``evals/_common/dino/.cache``.
    download : bool, default=True
        Whether to download weights if not already cached.
    drop_path : float, default=0.0
        Stochastic depth rate. Only supported for the ViT checkpoints.
    global_pool : bool, default=False
        For the ResNet-50 checkpoint, whether ``forward`` returns pooled features
        instead of the spatial token sequence. Ignored for ViTs, which always
        return the full token sequence.
    img_size : int, default=224
        Input image size. Position embeddings are bicubically resampled if this
        differs from the 224px the checkpoints were trained at.
    device : torch.device or str, optional
        Device to load the model onto.

    Returns
    -------
    model : nn.Module
        Loaded encoder, wrapped so it returns a ``(B, num_tokens, embed_dim)``
        token sequence.
    config : dict
        Model configuration info.
    """
    model_name = _canonicalize(model_name)
    model_config = MODEL_CONFIGS[model_name]
    patch_size = model_config["patch_size"]
    is_resnet = model_name == "dino_resnet50"

    cache_dir = pretrained_dir if pretrained_dir else DEFAULT_CACHE
    weights_path = os.path.join(cache_dir, model_name_to_weights[model_name])
    download_weights(model_name_to_url[model_name], weights_path, download=download, description=model_name)

    logger.info(f"Loading DINO model '{model_name}' from {weights_path}")
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    state_dict = extract_state_dict(checkpoint, candidate_keys=("teacher", "state_dict", "model"))

    if is_resnet:
        if drop_path != 0.0:
            raise ValueError(f"DINO ResNet-50 does not support drop_path, but {drop_path} was requested.")
        model = build_resnet("resnet50")
        load_resnet_state_dict(model, strip_fc(state_dict), model_name=model_name)
        model = wrap_resnet(
            model,
            model_name,
            global_pool=global_pool,
            img_size=img_size,
            device=device,
            output_stride=patch_size,
        )
        config = resnet_config(model_name, patch_size, dataset_name="ImageNet-1k")
        return model, config

    model = build_timm_vit(
        embed_dim=model_config["embed_dim"],
        depth=model_config["depth"],
        num_heads=model_config["num_heads"],
        patch_size=patch_size,
        img_size=img_size,
        drop_path=drop_path,
    )
    load_vit_state_dict(model, state_dict, model_name=model_name)
    model.eval()

    wrapper = TimmViTWrapper(model, num_classes=0)
    wrapper.grid_size = (img_size // patch_size, img_size // patch_size)
    if device is not None:
        wrapper = wrapper.to(device)

    config = {
        "model_name": model_name,
        "patch_size": patch_size,
        "cls_tokens": 1,
        "reg_tokens": 0,
        "use_rope": False,
        "use_layer_scale": False,
        "dataset_name": "ImageNet-1k",
    }

    logger.info(f"Loaded DINO model '{model_name}' (ImageNet-1k)")

    return wrapper, config
